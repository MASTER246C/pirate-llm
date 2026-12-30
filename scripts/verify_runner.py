"""Numerical and structured-generation regressions using tiny synthetic weights.

Requires numpy and tokenizers, no PyTorch, network, real corpus or real model.
Fixtures are program output used only for verification and deleted afterwards.
"""
import argparse
import json
from pathlib import Path
import socket
import struct
import subprocess
import tempfile
import time
import unittest
import urllib.request
import urllib.error
import numpy as np
from tokenizers import Tokenizer,models,pre_tokenizers,decoders,AddedToken

BINARY=None


def write_safetensors(path,weights):
    # Documented safetensors format: little-endian u64 header length, padded
    # JSON header, contiguous little-endian row-major tensor data. Fixture only.
    header={};data=[];offset=0
    for name,value in sorted(weights.items()):
        value=np.ascontiguousarray(value,dtype='<f4');raw=value.tobytes()
        header[name]={'dtype':'F32','shape':list(value.shape),'data_offsets':[offset,offset+len(raw)]}
        data.append(raw);offset+=len(raw)
    encoded=json.dumps(header,separators=(',',':')).encode();encoded+=b' '*((-len(encoded))%8)
    with Path(path).open('xb') as stream:stream.write(struct.pack('<Q',len(encoded)));stream.write(encoded);stream.write(b''.join(data))


def fixture(folder,grammar=False):
    folder.mkdir();specials=['<|endoftext|>','<|user|>','<|pirate|>','<|system|>']
    vocab={s:i for i,s in enumerate(specials)}
    for char in sorted(pre_tokenizers.ByteLevel.alphabet()):vocab[char]=len(vocab)
    tok=Tokenizer(models.BPE(vocab=vocab,merges=[]));tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False);tok.decoder=decoders.ByteLevel()
    tok.add_special_tokens([AddedToken(s,special=True) for s in specials]);tok.save(str(folder/'tokenizer.json'))
    cfg={'vocab':len(vocab),'dim':16,'heads':4,'layers':2,'ctx':4096,'rope_base':500000.,'softcap':30.,'dropout':0.}
    rng=np.random.default_rng(1720);weights={'tok.weight':rng.normal(0,.12,(cfg['vocab'],16)).astype('f4'),'norm.w':np.ones(16,dtype='f4')}
    for i in range(2):
        p=f'blocks.{i}.'
        for name,n in [('n1.w',16),('n2.w',16),('qn.w',4),('kn.w',4)]:weights[p+name]=rng.uniform(.9,1.1,n).astype('f4')
        for name,shape in [('qkv.weight',(48,16)),('proj.weight',(16,16)),('up.weight',(64,16)),('down.weight',(16,64))]:weights[p+name]=rng.normal(0,.05,shape).astype('f4')
    if grammar:
        weights['tok.weight'][:]=0;weights['tok.weight'][:,0]=1
        # Rank punctuation above whitespace. EOS wins whenever grammar permits.
        for rank,char in enumerate([' ', '\n','x','a','1',',',':','[',']','{','}','"']):
            ids=tok.encode(char).ids
            if len(ids)==1:weights['tok.weight'][ids[0],0]=1.1+rank*.05
        weights['tok.weight'][0,0]=2.0
        for name in weights:
            if name.endswith('.weight') and name!='tok.weight':weights[name][:]=0
    write_safetensors(folder/'model.safetensors',weights)
    (folder/'config.json').write_text(json.dumps(cfg),encoding='utf-8')
    return cfg,weights


def reference(ids,cfg,w):
    def norm(x,weight):return x/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+np.float32(1e-6))*weight
    t=len(ids);hd=cfg['dim']//cfg['heads'];x=w['tok.weight'][ids].copy()
    positions=np.arange(t,dtype='f4')[:,None]
    inv=(1/(cfg['rope_base']**(np.arange(0,hd,2,dtype='f4')/hd))).astype('f4')
    cos=np.cos(positions*inv).astype('f4')[None];sin=np.sin(positions*inv).astype('f4')[None]
    def rope(q):
        a,b=q[...,::2],q[...,1::2];return np.stack((a*cos-b*sin,a*sin+b*cos),axis=-1).reshape(q.shape)
    for i in range(cfg['layers']):
        p=f'blocks.{i}.';qkv=(norm(x,w[p+'n1.w'])@w[p+'qkv.weight'].T).reshape(t,3,cfg['heads'],hd).transpose(1,2,0,3)
        q=rope(norm(qkv[0],w[p+'qn.w']));k=rope(norm(qkv[1],w[p+'kn.w']));v=qkv[2]
        score=q@k.transpose(0,2,1)/np.float32(np.sqrt(hd));score=np.where(np.triu(np.ones((t,t),dtype=bool),1),-np.inf,score)
        ex=np.exp(score-np.max(score,axis=-1,keepdims=True));attention=ex/np.sum(ex,axis=-1,keepdims=True)
        y=(attention@v).transpose(1,0,2).reshape(t,cfg['dim']);x=x+y@w[p+'proj.weight'].T
        up=norm(x,w[p+'n2.w'])@w[p+'up.weight'].T;x=x+np.maximum(up,0)**2@w[p+'down.weight'].T
    logits=norm(x[-1],w['norm.w'])@w['tok.weight'].T
    return cfg['softcap']*np.tanh(logits/cfg['softcap'])


class NumericalTests(unittest.TestCase):
    def test_full_incremental_chunked_against_independent_numpy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);folder=root/'model';cfg,weights=fixture(folder)
            inputs=[[1,15,28,2],[3,8,19,250,6,17,9],[200]];path=root/'inputs.json';path.write_text(json.dumps(inputs))
            result=subprocess.run([BINARY,'--model-dir',str(folder),'--check-logits',str(path)],capture_output=True,text=True,timeout=20)
            self.assertEqual(result.returncode,0,result.stderr);actual=json.loads(result.stdout);worst=0.
            for ids,row in zip(inputs,actual):
                expected=reference(ids,cfg,weights)
                for mode in ['full','incremental','chunked']:
                    error=float(np.max(np.abs(expected-np.array(row[mode]))));worst=max(worst,error)
                    self.assertLess(error,1e-4,(ids,mode,error));self.assertEqual(len(row[mode]),cfg['vocab'])
            print('NUMERICAL_MAX_ABS_ERROR',worst,flush=True)
    def test_invalid_token_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);folder=root/'model';fixture(folder);path=root/'bad.json';path.write_text('[[99999]]')
            r=subprocess.run([BINARY,'--model-dir',str(folder),'--check-logits',str(path)],capture_output=True,text=True,timeout=20)
            self.assertNotEqual(r.returncode,0);self.assertIn('outside model vocabulary',r.stderr)


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory();cls.root=Path(cls.temp.name);folder=cls.root/'model';fixture(folder,grammar=True)
        sock=socket.socket();sock.bind(('127.0.0.1',0));cls.port=sock.getsockname()[1];sock.close();cls.base=f'http://127.0.0.1:{cls.port}'
        cls.process=subprocess.Popen([BINARY,'--model-dir',str(folder),'--port',str(cls.port),'--context','4096'],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        deadline=time.monotonic()+10
        while time.monotonic()<deadline:
            if cls.process.poll() is not None:raise RuntimeError(cls.process.communicate())
            try:
                with urllib.request.urlopen(cls.base+'/health',timeout=1) as response:
                    if json.load(response)['model_loaded']:return
            except OSError:time.sleep(.05)
        cls.process.terminate();cls.process.wait(timeout=5);raise RuntimeError('fixture runner startup timeout')
    @classmethod
    def tearDownClass(cls):
        cls.process.terminate()
        try:cls.process.communicate(timeout=5)
        except subprocess.TimeoutExpired:cls.process.kill();cls.process.communicate();raise RuntimeError('fixture runner failed to stop')
        finally:cls.temp.cleanup()
    def request(self,format=None,stream=False,predict=512,messages=None,path='/api/chat'):
        payload={'model':'pirate','messages':messages or [{'role':'user','content':'Ahoy'}],'stream':stream,'options':{'temperature':0,'num_predict':predict}}
        if format is not None:payload['format']=format
        request=urllib.request.Request(self.base+path,data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
        try:response=urllib.request.urlopen(request,timeout=15)
        except urllib.error.HTTPError as response:return response.code,response.read()
        with response:return response.status,response.read()
    def schema(self):
        item={'type':'object','properties':{'item':{'const':'rum'},'step':{'const':1}},'required':['item','step'],'additionalProperties':False}
        return {'type':'object','properties':{'orders':{'type':'array','minItems':6,'maxItems':6,'items':item}},'required':['orders'],'additionalProperties':False}
    def test_schema_forces_six_orders_during_sampling(self):
        code,body=self.request(self.schema());self.assertEqual(code,200,body);packet=json.loads(body)
        value=json.loads(packet['message']['content']);self.assertEqual(set(value),{'orders'});self.assertEqual(value['orders'],[{'item':'rum','step':1}]*6);self.assertTrue(packet['done'])
    def test_streamed_json_is_complete_and_valid(self):
        code,body=self.request(self.schema(),stream=True);self.assertEqual(code,200,body);packets=[json.loads(line) for line in body.splitlines()]
        self.assertNotIn('error',packets[-1]);self.assertTrue(packets[-1]['done']);text=''.join(p.get('message',{}).get('content','') for p in packets)
        self.assertEqual(len(json.loads(text)['orders']),6)
    def test_incomplete_schema_never_claimed_valid(self):
        code,body=self.request(self.schema(),predict=1);self.assertEqual(code,422,body);self.assertIn('incomplete',json.loads(body)['error'])
    def test_builtin_json_object(self):
        code,body=self.request('json');self.assertEqual(code,200,body);self.assertIsInstance(json.loads(json.loads(body)['message']['content']),dict)
    def test_external_schema_ref_is_rejected(self):
        code,body=self.request({'$ref':'https://example.invalid/schema'});self.assertEqual(code,422,body)
    def test_oversized_context_is_rejected(self):
        code,body=self.request(messages=[{'role':'user','content':'x'*5000}]);self.assertEqual(code,422,body);self.assertIn('context',json.loads(body)['error'])
    def test_stream_disconnect_frees_generation_slot(self):
        payload={'model':'pirate','messages':[{'role':'user','content':'Ahoy'}],'stream':True,'format':{'const':{'say':'x'*1500}},'options':{'temperature':0,'num_predict':2048}}
        req=urllib.request.Request(self.base+'/api/chat',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'})
        first=urllib.request.urlopen(req,timeout=15)
        try:
            code,body=self.request();self.assertEqual(code,429,body)
            with urllib.request.urlopen(self.base+'/health',timeout=2) as health:self.assertTrue(json.load(health)['model_loaded'])
        finally:first.close()
        time.sleep(.3)
        code,body=self.request();self.assertEqual(code,200,body)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('binary');args=p.parse_args();BINARY=str(Path(args.binary).resolve())
    unittest.main(argv=['verify_runner'],verbosity=2)
