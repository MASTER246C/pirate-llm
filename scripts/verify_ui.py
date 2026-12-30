"""Real browser workflow and screenshots of the no-model Quarterdeck.

Requires an existing authorized Playwright/Chromium installation. No account,
external requests, real model, private data or user's browser profile.
"""
import argparse
import json
from pathlib import Path
import socket
import subprocess
import time
import urllib.request
from playwright.sync_api import sync_playwright


def verify(binary,output):
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    sock=socket.socket();sock.bind(('127.0.0.1',0));port=sock.getsockname()[1];sock.close()
    base=f'http://127.0.0.1:{port}'
    server=subprocess.Popen([str(Path(binary).resolve()),'--port',str(port)],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    results=[];errors=[];external=[]
    try:
        deadline=time.monotonic()+10
        while time.monotonic()<deadline:
            if server.poll() is not None:raise RuntimeError(server.communicate())
            try:
                with urllib.request.urlopen(base+'/health',timeout=1) as r:json.load(r)
                break
            except OSError:time.sleep(.05)
        else:raise RuntimeError('no-model server did not start')
        with sync_playwright() as p:
            browser=p.chromium.launch(headless=True)
            try:
                desktop=browser.new_context(viewport={'width':1440,'height':1000},device_scale_factor=1,reduced_motion='reduce',accept_downloads=True)
                def route(request_route):
                    if request_route.request.url.startswith(base+'/'):request_route.continue_()
                    else:external.append(request_route.request.url);request_route.abort()
                desktop.route('**/*',route)
                page=desktop.new_page();page.on('pageerror',lambda error:errors.append(str(error)))
                page.goto(base,wait_until='networkidle');page.locator('#notice').filter(has_text='Load your authorized Pirate weights').wait_for()
                assert page.locator('h1').inner_text().startswith('Fair winds.')
                assert page.locator('.message.assistant').count()==0
                assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
                assert page.locator('#new-log span').inner_text()=='+'
                assert page.locator('.avatar svg').count()==1
                page.screenshot(path=str(output/'desktop.png'),full_page=True);results.append('desktop offline state and layout')
                page.locator('#prompt').fill('A synthetic browser test.');page.locator('#prompt').press('Shift+Enter')
                assert '\n' in page.locator('#prompt').input_value()
                page.locator('#prompt').press('Enter');page.wait_for_timeout(100)
                assert page.locator('.message.assistant').count()==0 and page.locator('#prompt').input_value()
                results.append('keyboard newline and honest offline send')
                page.locator('#new-log').click();assert page.locator('#prompt').input_value()==''
                page.locator('#settings-footer').click();page.locator('#temperature').focus();page.keyboard.press('Home')
                for _ in range(11):page.keyboard.press('ArrowRight')
                page.locator('#tokens').select_option('128');page.locator('#remember').check();page.locator('.settings-done').click();page.reload(wait_until='networkidle')
                page.locator('#settings-footer').click();assert page.locator('#temperature').input_value()=='1.1';assert page.locator('#tokens').input_value()=='128';assert page.locator('#remember').is_checked()
                page.locator('#remember').uncheck();page.locator('.settings-done').click();assert page.evaluate("localStorage.getItem('quarterdeck-v1')")==None
                results.append('preferences opt-in and storage erasure')
                danger='<img src=x onerror=alert(1)>'
                fixture={'settings':{'remember':True,'temperature':'bad','tokens':'bad'},'messages':[{'role':'assistant','content':danger}]}
                page.evaluate("value=>localStorage.setItem('quarterdeck-v1',JSON.stringify(value))",fixture);page.reload(wait_until='networkidle')
                assert page.locator('.message-text').inner_text()==danger and page.locator('.message-text img').count()==0
                page.locator('#settings-footer').click();assert page.locator('#temperature').input_value()=='0.8';assert page.locator('#tokens').input_value()=='256';page.locator('.settings-done').click()
                with page.expect_download() as info:page.locator('#export').click()
                download=info.value;assert download.suggested_filename=='quarterdeck-log.txt';download.save_as(str(output/'export-test.txt'))
                assert danger in (output/'export-test.txt').read_text(encoding='utf-8')
                results.append('untrusted saved text is inert and export works')
                page.evaluate('localStorage.clear()');desktop.close()
                mobile=browser.new_context(viewport={'width':390,'height':844},device_scale_factor=1,is_mobile=True,has_touch=True,reduced_motion='reduce')
                mobile.route('**/*',route);page=mobile.new_page();page.on('pageerror',lambda error:errors.append(str(error)));page.goto(base,wait_until='networkidle')
                page.locator('#notice').filter(has_text='Load your authorized Pirate weights').wait_for()
                assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
                last=page.locator('.starters button').last.bounding_box();composer=page.locator('.composer-area').bounding_box()
                assert last['y']+last['height']<=composer['y']+1, 'mobile starter clipped by composer'
                page.screenshot(path=str(output/'mobile.png'),full_page=True)
                page.locator('#menu').click();assert page.locator('#menu').get_attribute('aria-expanded')=='true'
                page.locator('#scrim').click(position={'x':350,'y':200});assert page.locator('#menu').get_attribute('aria-expanded')=='false'
                page.locator('#settings-footer').click();assert page.locator('#settings').is_visible();page.locator('.settings-done').click()
                results.append('mobile no overflow, navigation and preferences');mobile.close()
                assert not errors,errors
                assert not external,external
            finally:browser.close()
        record={'status':'passed','checks':results,'page_errors':errors,'external_requests':external,'model':'none','screenshots':['desktop.png','mobile.png']}
        (output/'browser-results.json').write_text(json.dumps(record,indent=2)+'\n',encoding='utf-8');print(json.dumps(record,indent=2))
    finally:
        server.terminate()
        try:stdout,stderr=server.communicate(timeout=5)
        except subprocess.TimeoutExpired:server.kill();stdout,stderr=server.communicate();raise RuntimeError('server required forced shutdown')
        (output/'server.stdout').write_bytes(stdout);(output/'server.stderr').write_bytes(stderr)
        if errors:(output/'page-errors.json').write_text(json.dumps(errors))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('binary');p.add_argument('output');a=p.parse_args();verify(a.binary,a.output)
