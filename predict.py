from pathlib import Path
import json
import pandas as pd
import numpy as np
import xgboost as xgb

ROOT = Path(__file__).resolve().parent
ADDONS = ['OnlineSecurity','OnlineBackup','DeviceProtection','TechSupport','StreamingTV','StreamingMovies']
LIMITS = {'tenure':(0,72),'MonthlyCharges':(0.,10000.),'TotalCharges':(0.,1000000.)}

class Model:
    def __init__(self, root=ROOT):
        self.cfg = json.loads((root/'schema.json').read_text())
        self.booster = xgb.Booster()
        self.booster.load_model(root/'model.ubj')
        self.booster.set_param({'nthread': 1, 'device':'cpu'})
        self.threshold = self.cfg['threshold']

    def prepare(self, data):
        c = self.cfg
        missing = set(c['inputs']) - set(data)
        if missing:
            raise ValueError('Missing columns: '+', '.join(sorted(missing)))
        d = data[c['inputs']].copy()
        for k,(low,high) in LIMITS.items():
            d[k] = pd.to_numeric(d[k],errors='coerce')
            if k=='TotalCharges':
                blank = data[k].isna() | data[k].astype(str).str.strip().eq('')
                d.loc[blank & d.tenure.eq(0),k] = 0.
            if not d[k].between(low,high).fillna(False).all():
                raise ValueError(f'Check {k} (allowed {low} to {high}).')
        if (d.tenure % 1).any():
            raise ValueError('Tenure must contain whole months.')
        for k, choices in c['categories'].items():
            d[k] = d[k].astype(str).str.strip()
            if not d[k].isin(choices).all():
                raise ValueError(f'Check {k}. Allowed values: '+', '.join(choices))
        if not d.SeniorCitizen.isin([0,1]).all():
            raise ValueError('SeniorCitizen must be 0 or 1.')
        for k in ADDONS:
            if (d[k].eq('No internet service') != d.InternetService.eq('No')).any():
                raise ValueError(f'{k} conflicts with InternetService.')
        if (d.MultipleLines.eq('No phone service') != d.PhoneService.eq('No')).any():
            raise ValueError('MultipleLines conflicts with PhoneService.')
        d['ServiceCount'] = d[ADDONS].eq('Yes').sum(axis=1)
        d['IsNewCustomer'] = d.tenure.le(12).astype(int)
        d['AutoPayment'] = d.PaymentMethod.str.contains('automatic',case=False).astype(int)
        d['HasSupport'] = (d.TechSupport.eq('Yes') | d.OnlineSecurity.eq('Yes')).astype(int)
        cols = [(d[k]-m)/s for k,m,s in c['scalers']]
        cols.extend(d[k].eq(v) for k,values in c['categories'].items() for v in values)
        cols.extend(d[k] for k in c['remaining'])
        return xgb.DMatrix(np.column_stack(cols).astype('float32'), nthread=1)

    def score(self, data, explain=False):
        matrix = self.prepare(data)
        p = self.booster.predict(matrix)
        if not explain:
            return p
        effects = self.booster.predict(matrix,pred_contribs=True)[0,:-1]
        top = pd.Series(effects,index=self.cfg['names']).sort_values(key=abs,ascending=False).head(6)
        return p,top
