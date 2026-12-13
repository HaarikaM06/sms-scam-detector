"""SMS scam checker web demo. Run: python app.py  then open http://127.0.0.1:8000"""
import html, pickle
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs

name, model = pickle.load(open("model.pkl", "rb"))
PAGE = """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>SMS Scam Detector</title>
<body style="font-family:sans-serif;max-width:560px;margin:40px auto;padding:0 16px">
<h2>SMS Scam Detector</h2><form method="post">
<textarea name="sms" rows="6" style="width:100%" placeholder="Paste a message">{sms}</textarea>
<p><button>Check</button></p></form>{result}
<p style="color:#666;font-size:13px">Model: {name}. A student prototype; it can be wrong.</p>"""

class H(BaseHTTPRequestHandler):
    def send(self, sms="", result=""):
        body = PAGE.format(sms=html.escape(sms), result=result, name=name).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(body)
    def do_GET(self):
        self.send()
    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        sms = parse_qs(self.rfile.read(n).decode()).get("sms", [""])[0]
        if not sms.strip():
            return self.send()
        spam = model.predict([sms])[0]
        colour, label = ("#c62828", "SPAM / SCAM") if spam else ("#2e7d32", "Looks legitimate")
        score = model.decision_function([sms])[0]
        self.send(sms, f'<h3 style="color:{colour}">{label}</h3><p>Decision score: {score:+.2f} (above 0 means spam)</p>')

print("Open http://127.0.0.1:8000  (Ctrl+C to stop)")
HTTPServer(("127.0.0.1", 8000), H).serve_forever()
