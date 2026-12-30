"""Loopback HTTP smoke test; run only in an admitted verification slot.
No real model, user data, internet or persistent service is used.
"""
import argparse
import json
import socket
import subprocess
import time
import unittest
import urllib.request
import urllib.error

BINARY=None
class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sock=socket.socket();sock.bind(('127.0.0.1',0));cls.port=sock.getsockname()[1];sock.close()
        cls.base=f'http://127.0.0.1:{cls.port}'
        cls.process=subprocess.Popen([BINARY,'--port',str(cls.port)],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
        deadline=time.monotonic()+10
        while time.monotonic()<deadline:
            if cls.process.poll() is not None:raise RuntimeError(cls.process.communicate())
            try:
                with urllib.request.urlopen(cls.base+'/health',timeout=1) as response:json.load(response)
                return
            except OSError:time.sleep(.1)
        cls.process.terminate();cls.process.wait(timeout=5);raise RuntimeError('server did not start')
    @classmethod
    def tearDownClass(cls):
        cls.process.terminate()
        try:cls.process.communicate(timeout=5)
        except subprocess.TimeoutExpired:cls.process.kill();cls.process.communicate();raise RuntimeError('server required forced shutdown')
    def request(self,path,body=None,headers=None):
        request=urllib.request.Request(self.base+path,data=None if body is None else json.dumps(body).encode(),headers={'Content-Type':'application/json',**(headers or {})})
        try:response=urllib.request.urlopen(request,timeout=3)
        except urllib.error.HTTPError as response:return response.code,dict(response.headers),response.read()
        with response:return response.status,dict(response.headers),response.read()
    def test_health_without_model(self):
        code,_,body=self.request('/health');self.assertEqual(code,200);self.assertIs(json.loads(body)['model_loaded'],False)
    def test_no_fabricated_model(self):
        code,_,body=self.request('/api/tags');self.assertEqual(code,200);self.assertEqual(json.loads(body)['models'],[])
    def test_all_bundled_assets(self):
        for path in ['/','/style.css','/app.js','/mark.svg','/chart.svg','/ship.svg']:
            code,headers,body=self.request(path);self.assertEqual(code,200);self.assertGreater(len(body),50)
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
    p=argparse.ArgumentParser();p.add_argument('binary');a=p.parse_args();BINARY=a.binary
    unittest.main(argv=['http_smoke'],verbosity=2)
