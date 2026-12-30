"""Loopback HTTP smoke test; run only in an admitted verification slot.
No real model, user data, internet or persistent service is used.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
import time
import unittest
import urllib.request
import urllib.error

BINARY=None
ARTIFACTS=None
ASSETS={'/':'index.html','/style.css':'style.css','/app.js':'app.js',
        '/mark.svg':'mark.svg','/chart.svg':'chart.svg','/ship.svg':'ship.svg'}
class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sock=socket.socket();sock.bind(('127.0.0.1',0));cls.port=sock.getsockname()[1];sock.close()
        cls.base=f'http://127.0.0.1:{cls.port}'
        cls.process=None;cls.server_log=tempfile.TemporaryFile(dir=ARTIFACTS)
        cls.addClassCleanup(cls.stop_server)
        # A file drains child output without a background reader or pipe limit.
        cls.process=subprocess.Popen([BINARY,'--port',str(cls.port)],stdout=cls.server_log,stderr=subprocess.STDOUT)
        # These tests target one loopback server, independent of ambient proxies.
        cls.opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        deadline=time.monotonic()+10
        while time.monotonic()<deadline:
            if cls.process.poll() is not None:
                cls.server_log.seek(0);raise RuntimeError(cls.server_log.read().decode('utf-8',errors='replace'))
            try:
                with cls.opener.open(cls.base+'/health',timeout=1) as response:json.load(response)
                return
            except OSError:time.sleep(.1)
        raise RuntimeError('server did not start')
    @classmethod
    def stop_server(cls):
        try:
            if cls.process is not None:
                if cls.process.poll() is None:cls.process.terminate()
                try:cls.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    cls.process.kill();cls.process.wait(timeout=5)
                    raise RuntimeError('server required forced shutdown')
        finally:
            try:
                if ARTIFACTS is not None:
                    cls.server_log.seek(0)
                    with (ARTIFACTS/'server.log').open('wb') as outgoing:shutil.copyfileobj(cls.server_log,outgoing)
            finally:cls.server_log.close()
    def request(self,path,body=None,headers=None):
        request=urllib.request.Request(self.base+path,data=None if body is None else json.dumps(body).encode(),headers={'Content-Type':'application/json',**(headers or {})})
        record={'path':path,'method':request.get_method()};started=time.perf_counter()
        try:
            try:response=self.opener.open(request,timeout=3)
            except urllib.error.HTTPError as error:response=error
            record['header_seconds']=time.perf_counter()-started
            # HTTPError is a response object too and must be explicitly closed.
            with response:
                content=response.read();record['status']=response.status;record['bytes']=len(content)
                return response.status,dict(response.headers),content
        except Exception as error:
            record['error']=type(error).__name__;raise
        finally:
            record['total_seconds']=time.perf_counter()-started
            if ARTIFACTS is not None:
                with (ARTIFACTS/'requests.ndjson').open('a',encoding='utf-8') as outgoing:outgoing.write(json.dumps(record)+'\n')
    def test_health_without_model(self):
        code,_,body=self.request('/health');self.assertEqual(code,200);self.assertIs(json.loads(body)['model_loaded'],False)
    def test_no_fabricated_model(self):
        code,_,body=self.request('/api/tags');self.assertEqual(code,200);self.assertEqual(json.loads(body)['models'],[])
    def test_all_bundled_assets(self):
        for path,filename in ASSETS.items():
            with self.subTest(path=path):
                code,headers,body=self.request(path);self.assertEqual(code,200);self.assertGreater(len(body),50)
                expected=(Path(__file__).resolve().parents[1]/'ui'/filename).read_bytes()
                self.assertEqual(hashlib.sha256(body).hexdigest(),hashlib.sha256(expected).hexdigest(),'embedded asset differs from source')
                self.assertIn("frame-ancestors 'none'",headers.get('content-security-policy',''));self.assertEqual(headers.get('x-content-type-options'),'nosniff')
    def test_no_path_escape(self):self.assertEqual(self.request('/private/HANDOFF.md')[0],404)
    def test_wrong_origin(self):self.assertEqual(self.request('/api/tags',headers={'Origin':'https://example.invalid'})[0],403)
    def test_wrong_host(self):self.assertEqual(self.request('/health',headers={'Host':'example.invalid'})[0],403)
    def test_same_origin(self):self.assertEqual(self.request('/health',headers={'Origin':self.base})[0],200)
    def test_no_model_is_explicit_error(self):self.assertEqual(self.request('/api/chat',{'model':'pirate','messages':[{'role':'user','content':'Ahoy'}],'stream':False})[0],503)
    def test_unknown_model(self):self.assertEqual(self.request('/api/chat',{'model':'other','messages':[]})[0],404)
    def test_invalid_options(self):self.assertEqual(self.request('/api/chat',{'model':'pirate','messages':[],'options':{'num_predict':0}})[0],400)
    def test_unsupported_fields(self):self.assertEqual(self.request('/api/chat',{'model':'pirate','messages':[],'tools':[]})[0],422)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('binary');p.add_argument('--artifacts',type=Path)
    a=p.parse_args();BINARY=a.binary;ARTIFACTS=a.artifacts
    if ARTIFACTS is not None:ARTIFACTS.mkdir(parents=True,exist_ok=False)
    unittest.main(argv=['http_smoke'],verbosity=2)
