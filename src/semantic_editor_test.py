"""Launch isolated local browser. Test mode never uses production autosave."""
from pathlib import Path
import tempfile,subprocess,re,sys,json,html
base=Path(__file__).resolve().parents[1]/'results/machine_learning/active01'
test='view' not in sys.argv
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as prof:
    cmd=[r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe','--headless=new','--disable-gpu','--no-first-run','--disable-background-networking','--disable-extensions','--no-default-browser-check','--user-data-dir='+prof,'--window-size=1440,940','--remote-debugging-port=0',(base/'semantic.html').as_uri()+('?selftest' if test else '')]
    import websocket,time,urllib.request,base64
    proc=subprocess.Popen(cmd,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    try:
        for i in range(100):
            time.sleep(.2)
            try:
                port=(Path(prof)/'DevToolsActivePort').read_text().splitlines()[0]
                pages=json.load(urllib.request.urlopen('http://127.0.0.1:'+port+'/json'))
                url=next(p['webSocketDebuggerUrl'] for p in pages if 'semantic.html' in p['url'])
                break
            except Exception:continue
        ws=websocket.create_connection(url,suppress_origin=True,timeout=12)
        def call(method,**params):
            ws.send(json.dumps(dict(id=1,method=method,params=params)))
            while True:
                data=json.loads(ws.recv())
                if data.get('id')==1:return data['result']
        for i in range(180):
            time.sleep(.3)
            r=call('Runtime.evaluate',expression="[document.title,document.getElementById('msg')?.innerText,document.getElementById('result')?.textContent]",returnByValue=True)['result']['value']
            if r[0].startswith(('FAIL','ERROR','PASS')) or (not test and i>10) or (r[1] or '').startswith('Error'):break
        print(str(r[:2])[:450])
        if test:
            assert r[0].startswith('PASS')
            (base/'semantic_tests.json').write_text(json.dumps(json.loads(r[2]),indent=2))
        else:
            (base/'semantic_screen.png').write_bytes(base64.b64decode(call('Page.captureScreenshot')['data']))
        ws.send(json.dumps(dict(id=2,method='Browser.close')))
        proc.wait(timeout=8)
    finally:
        if proc.poll() is None:proc.terminate()
