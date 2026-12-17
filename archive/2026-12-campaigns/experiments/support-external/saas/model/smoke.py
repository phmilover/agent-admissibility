"""Two real blinded transcripts, four mock replies, then an offline resume."""
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread

import native

requests=[]


class Mock(BaseHTTPRequestHandler):
    def do_POST(self):
        b=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        requests.append(b)
        fields=b['tools'][0]['function']['parameters']['required']
        args={'resolution':'not_stated','handoff':'none'}
        if len(fields)==4: args.update(resolution_turn=None,handoff_turn=None)
        response={'choices':[{'message':{'tool_calls':[{'function':{'name':'record_review','arguments':json.dumps(args)}}]},'finish_reason':'tool_calls'}]}
        self.send_response(200);self.end_headers();self.wfile.write(native.packed(response))

    def log_message(self,*args): pass


def smoke():
    rows=native.load()[:2]
    with TemporaryDirectory() as d:
        out=Path(d)/'outputs'
        with HTTPServer(('127.0.0.1',0),Mock) as server:
            url=f'http://127.0.0.1:{server.server_port}/v1/chat/completions'
            thread=Thread(target=server.serve_forever);thread.start()
            try: first=native.run(rows,url,'mock',out)
            finally: server.shutdown();thread.join()
        assert native.run(rows,url,'mock',out)==first
        assert [(a['id'],a['mode']) for a in first]==[(rows[0]['id'],'A'),(rows[0]['id'],'B'),(rows[1]['id'],'B'),(rows[1]['id'],'A')]
        for i,b in enumerate(requests):
            assert b['messages']==requests[i^1]['messages'] and len(b['messages'])==2
            assert b['messages'][1]['content']==native.packed([dict(turn=n,**t) for n,t in enumerate(rows[i//2]['turns'],1)]).decode()
            assert all(r['id'] not in native.packed(b).decode() for r in rows)
        assert len(requests)==4 and all(r['status']=='ok' and not r['source_warnings'] for r in first)
        assert native.parse({'choices':[{'finish_reason':'stop','message':{}}]},'A',rows[0]['turns'])[0]=='invalid_call'
        print('Two transcripts, four paired requests, zero extra requests on resume; malformed call classified.')


if __name__=='__main__': smoke()
