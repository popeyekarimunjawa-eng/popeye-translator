import {textToParadeeTokens} from './g2p.js';
import {encodeWav} from './wav.js';
import {SPEAKERS,applyAcousticDsp,peakNormalize} from './dsp.js';
let ready;
async function init(){
 if(!ready) ready=(async()=>{
  if(!window.ort) await new Promise((resolve,reject)=>{const s=document.createElement('script');s.src='https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.all.min.js';s.onload=resolve;s.onerror=()=>reject(Error('Nie można pobrać ONNX Runtime'));document.head.append(s)});
  const ort=window.ort;ort.env.wasm.numThreads=1;ort.env.wasm.wasmPaths='https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
  const cfg=await fetch(new URL('./models/vocab.json',import.meta.url));if(!cfg.ok)throw Error('Brak vocab.json');
  const vocab=await cfg.json();const session=await ort.InferenceSession.create(new URL('./models/arbo_paradee_8m.onnx',import.meta.url).href,{executionProviders:['wasm'],graphOptimizationLevel:'all'});return {ort,vocab,session};
 })().catch(e=>{ready=null;throw e});return ready;
}
export async function generate(text,lang,persona){const {ort,vocab,session}=await init();const {inputIds,tokens}=textToParadeeTokens(text,vocab,lang);if(!tokens.length)throw Error('Brak fonemów');const r=await session.run({input_ids:new ort.Tensor('int64',inputIds,[1,inputIds.length]),speed:new ort.Tensor('float32',new Float32Array([1]),[1])});const samples=await applyAcousticDsp(r.waveform.data,24000,(SPEAKERS[persona]||SPEAKERS.arbo).dsp);return encodeWav(peakNormalize(samples,0.95),24000);}
