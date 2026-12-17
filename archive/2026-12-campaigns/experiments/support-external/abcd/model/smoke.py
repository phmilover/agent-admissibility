"""Offline smoke with independent illustrative turns, not evaluator data."""
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import json
import run

rows=[dict(id='LOCAL-A',field='request',turns=[dict(role='customer',text='Please have a manager call me.')]),
      dict(id='LOCAL-B',field='state',turns=[dict(role='customer',text='I tried the order again; the error persists.')]),
      dict(id='LOCAL-C',field='state',turns=[dict(role='customer',text='I tried the order again; the error persists.'),
           dict(role='agent',text='Try again after the page refresh.'),dict(role='customer',text='The order went through this time.')])]
pred=[{'label':'direct','turn':1},{'label':'failing','turn':1},{'label':'working','turn':3}]
bodies=[]


class Mock(BaseHTTPRequestHandler):
    def do_POST(self):
        b=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        answer=pred[len(bodies)]
        bodies.append(b)
        raw={'choices':[{'finish_reason':'tool_calls','message':{'tool_calls':[{'function':{'name':'select_evidence','arguments':json.dumps(answer)}}]}}]}
        self.send_response(200);self.end_headers();self.wfile.write(run.packed(raw))

    def log_message(self,*args): pass


if __name__=='__main__':
    with TemporaryDirectory() as d:
        with HTTPServer(('127.0.0.1',0),Mock) as s:
            endpoint=f'http://127.0.0.1:{s.server_port}/v1/chat/completions'
            t=Thread(target=s.serve_forever);t.start()
            try: result=run.run(rows,endpoint,'mock',Path(d))
            finally: s.shutdown();t.join()
        assert run.run(rows,endpoint,'mock',Path(d))==result
        assert [r['prediction'] for r in result]==pred and all(r['source_shape_valid'] for r in result)
        assert len(bodies)==3
        for row,b in zip(rows,bodies):
            assert row['id'] not in run.packed(b).decode() and len(b['messages'])==2
            assert json.loads(b['messages'][1]['content'])==[dict(turn=i,**v) for i,v in enumerate(row['turns'],1)]
        assert len(run.load())==67
        print('Three synthetic observations, exact public turns, 67 frozen inputs, zero-call resume passed.')
