"""Offline plumbing test with predetermined fixture replies, including an unverified retry."""
from http.server import BaseHTTPRequestHandler,HTTPServer
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import extract

FIXTURES=[
    ([('customer','My picture will not send.'),('agent','Please restart and send an MMS again.'),
      ('customer','I restarted. I will try it next.')],('unknown',None,'')),
    ([('customer','The MMS does not send.'),('agent','Try again on mobile data.'),
      ('customer','The photo sent this time!')],('working',3,'The photo sent')),
    ([('customer','I cannot send an MMS.'),('agent','Reset the access point and retest.'),
      ('customer','I tried again. MMS still fails.')],('failing',3,'MMS still fails.'))]
seen=[]


class Mock(BaseHTTPRequestHandler):
    def do_POST(self):
        req=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        idx=len(seen);seen.append(req)
        label,n,quote=FIXTURES[idx][1]
        args=dict(customer_reported_mms=label,source_turn=n,quote=quote)
        raw={'choices':[{'finish_reason':'tool_calls','message':{'tool_calls':[{'function':{'name':'record_review','arguments':json.dumps(args)}}]}}]}
        self.send_response(200);self.end_headers();self.wfile.write(extract.packed(raw))

    def log_message(self,*args): pass


if __name__=='__main__':
    rows=[dict(id=f'LOCAL-ONLY-{i}',turns=[dict(role=r,text=t) for r,t in turns]) for i,(turns,_) in enumerate(FIXTURES)]
    with TemporaryDirectory() as d:
        with HTTPServer(('127.0.0.1',0),Mock) as server:
            endpoint=f'http://127.0.0.1:{server.server_port}/v1/chat/completions'
            thread=Thread(target=server.serve_forever);thread.start()
            try: result=extract.run(rows,endpoint,'mock',Path(d))
            finally: server.shutdown();thread.join()
        assert extract.run(rows,endpoint,'mock',Path(d))==result and len(seen)==3
        for row,req,r in zip(rows,seen,result):
            assert row['id'] not in extract.packed(req).decode() and r['source_shape_valid']
            assert len(req['messages'])==2 and [dict(turn=i,**t) for i,t in enumerate(row['turns'],1)]==json.loads(req['messages'][1]['content'])
        raw=result[1]['raw']
        args=dict(customer_reported_mms='working',source_turn=2,quote='mobile data')
        raw['choices'][0]['message']['tool_calls'][0]['function']['arguments']=json.dumps(args)
        assert extract.parse(raw,rows[1]['turns'])[2] is False
        assert len(extract.load())==196
        print('Three synthetic fixtures and zero-call resume passed; 196 blinded external inputs passed local structural and credential-format checks.')
