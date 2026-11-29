from pathlib import Path
import math
import os
from threading import BoundedSemaphore
import pandas as pd
from flask import Flask, request, jsonify, send_file
from waitress import serve
ROOT=Path(__file__).resolve().parent
app=Flask(__name__,static_folder=None)
app.config['MAX_CONTENT_LENGTH']=20*1024*1024
slots=BoundedSemaphore(2)
@app.before_request
def limit_work():
    if request.path.startswith('/api/'):
        if not slots.acquire(blocking=False): return jsonify(error='الخادم مشغول، حاول لاحقًا'),503
        from flask import g
        g.slot=True
@app.teardown_request
def release_work(error):
    from flask import g
    if g.pop('slot',False): slots.release()
@app.after_request
def privacy_headers(response):
    response.headers['Cache-Control']='no-store'
    response.headers['X-Content-Type-Options']='nosniff'
    response.headers['Referrer-Policy']='no-referrer'
    return response
from sklearn.ensemble import IsolationForest
import numpy as np
@app.get('/')
def home():
    return send_file(ROOT/'AuditAI_V13.html')
@app.post('/api/batch')
def batch():
    try:
        d=request.get_json(); rows=d['rows']; history=d.get('history',[])
        if not rows or len(rows)+len(history)>20000: raise ValueError('Invalid row count')
        ref=history or rows; output={}; cache={}
        for x in rows+history:
            if not math.isfinite(float(x['amount'])) or float(x['amount'])<=0: raise ValueError('Invalid amount')
        for r in rows:
            currency=r.get('currency',''); account=r.get('account','')
            if not account: continue
            key=(currency,account)
            if key not in cache:
                pool=[x for x in ref if x.get('currency','')==currency and x.get('account','')==account]
                if len(pool)<20: cache[key]=None; continue
                a=np.log1p(np.array([float(x['amount']) for x in pool]))[:,None]
                model=IsolationForest(n_estimators=100,random_state=42,n_jobs=1).fit(a)
                scores=-model.score_samples(a)
                cache[key]=(model,float(np.quantile(scores,.98)),len(pool),float(np.median(np.expm1(a))))
            if cache[key] is None: continue
            model,threshold,n,med=cache[key]
            score=float(-model.score_samples([[np.log1p(float(r['amount']))]])[0])
            output[r['id']]={'flagged':score>threshold,'score':score,'threshold':threshold,'scope':'account','count':n,'median':med}
        return jsonify(items=output,mode='historical' if history else 'retrospective')
    except (ValueError,TypeError,KeyError) as e: return jsonify(error='تعذر معالجة البيانات؛ تحقق من صيغة الملف والحقول'),400

@app.post('/api/import')
def import_file():
    try:
        f=request.files['file']
        suffix=Path(f.filename).suffix.lower()
        if suffix=='.csv':
            import csv, io
            raw=f.read()
            try: txt=raw.decode('utf-8-sig')
            except UnicodeDecodeError: txt=raw.decode('cp1256')
            try: dialect=csv.Sniffer().sniff(txt[:8192], delimiters=',;\t')
            except csv.Error: dialect=csv.excel
            sheets={'CSV':list(csv.reader(io.StringIO(txt),dialect))}
        elif suffix in ('.xlsx','.xls'):
            sheets={k:v.fillna('').astype(str).values.tolist() for k,v in pd.read_excel(f,sheet_name=None,header=None,dtype=object).items()}
        else: raise ValueError('صيغة غير مدعومة')
        if sum(len(v) for v in sheets.values())>10000: raise ValueError('الحد التجريبي 10000 صف')
        return jsonify(sheets=[{'name':k,'rows':v} for k,v in sheets.items()])
    except Exception as e:
        return jsonify(error='تعذر معالجة البيانات؛ تحقق من صيغة الملف والحقول'),400

if __name__=='__main__':
    print('AuditAI API ready: http://127.0.0.1:5008',flush=True)
    serve(app,host='0.0.0.0',port=int(os.environ.get('PORT','5008')),threads=4)
