"""Independent loopback SSE regression; fails on timing, history, or recovery errors."""
import http.server
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

CLI = Path(sys.argv[1] if len(sys.argv) > 1 else 'build/basalt-cli.exe').resolve()
seen = []
def event(value):
    return ('data: ' + json.dumps({'choices': [{'delta': {'content': value}, 'finish_reason': None}]}, ensure_ascii=False) + '\r\n\r\n').encode('utf-8')
DONE = b'data: [DONE]\r\n\r\n'

class Mock(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass
    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        history = payload['messages']
        seen.append(history)
        message = history[-1]['content']
        self.send_response(500 if message == 'http500' else 200)
        self.send_header('Content-Type', 'text/event-stream')
        self.send_header('Connection', 'close')
        self.end_headers()
        def send(data):
            self.wfile.write(data)
            self.wfile.flush()
        if message == 'delay':
            send(event('FIRST_MARK')); time.sleep(.8)
            send(event('SECOND_MARK')); time.sleep(.4); send(DONE)
        elif message == 'badjson':
            send(b'data: {bad}\r\n\r\n')
        elif message == 'eof':
            send(event('PARTIAL_MARK'))  # clean transport EOF, missing terminal event
        elif message == 'http500':
            send(b'error')
        elif message == 'utf8':
            data = event('\u4f60\u597d'); offset = data.index('\u4f60'.encode())
            send(data[:offset+1]); time.sleep(.1); send(data[offset+1:]); send(DONE)
        else:
            send(event('RECOVERED_' + message) + DONE)

def main():
    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Mock)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    messages = ['delay', 'badjson', 'recover1', 'eof', 'recover2', 'http500', 'recover3', 'utf8']
    feed = ('/base http://127.0.0.1:' + str(server.server_port) + '\n' + '\n'.join(messages) + '\n/exit\n').encode()
    p = subprocess.Popen([str(CLI)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    output = bytearray(); marks = {}; t0 = time.monotonic()
    def read():
        while True:
            b = p.stdout.read(1)
            if not b: break
            output.extend(b)
            for m in (b'FIRST_MARK',b'SECOND_MARK'):
                if m not in marks and m in output: marks[m] = time.monotonic()-t0
    thread = threading.Thread(target=read); thread.start()
    try:
        p.stdin.write(feed); p.stdin.close(); p.wait(timeout=30); thread.join(timeout=3)
        assert p.returncode == 0, p.returncode
        assert len(marks) == 2 and marks[b'SECOND_MARK']-marks[b'FIRST_MARK'] >= .5, marks
        assert [h[-1]['content'] for h in seen] == messages
        for error_index in (1,3,5):
            assert messages[error_index] not in [m['content'] for m in seen[error_index+1][:-1]], seen[error_index+1]
        assert 'PARTIAL_MARK' not in [m['content'] for m in seen[4]], seen[4]
        out = output.decode('utf-8')
        assert all('RECOVERED_'+m in out for m in ('recover1','recover2','recover3'))
        assert out.count('rolled back') >= 2 and ('HTTP 500' in out or 'request failed' in out)
        assert '\u4f60\u597d' in out
        print('PASS: measured SSE gap %.3fs; UTF-8/CRLF; malformed JSON, missing DONE and HTTP500; exact history rollback; exit 0' % (marks[b'SECOND_MARK']-marks[b'FIRST_MARK']))
    finally:
        if p.poll() is None: p.kill(); p.wait()
        server.shutdown(); server.server_close()
if __name__ == '__main__': main()
