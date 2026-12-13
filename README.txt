SMS Scam Detector - how to run (needs Python 3.10+)

1. Unzip, open a terminal in this folder.
2. pip install -r requirements.txt
3. python train.py      (trains, prints results, saves model.pkl)
4. python app.py        (then open http://127.0.0.1:8000 in a browser)

On Windows, if "python" is not found, use "py".
Data: SMS Spam Collection (Almeida & Hidalgo, UCI, CC BY 4.0).
