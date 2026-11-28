"""Inference adapter for a trained original three-view Inspector and a fitted DistanceGate."""
import numpy as np
from uwb_osr.data import MVDataset
from uwb_osr.inspector import extract, anomaly_scores


class InspectorWithDistance:
    def __init__(self, model, inspectors, config, class_ids, gate, device='cpu'):
        if config.n_views != 3:
            raise ValueError('this distance descriptor requires Left, Top and Right echoes')
        self.model = model
        self.inspectors = inspectors
        self.config = config
        self.class_ids = np.asarray(class_ids, dtype=np.int64)
        self.gate = gate
        self.device = device

    def predict(self, raw, enabled=True):
        """Return original gesture IDs on acceptance, and -1 for unknown."""
        raw = np.asarray(raw)
        if raw.ndim!=4 or raw.shape[1:]!=(3,90,189):
            raise ValueError('expected an array of three-view raw echoes')
        output = np.empty(len(raw), dtype=np.int64)
        views = list(range(3))
        for start in range(0, len(raw), 128):
            batch = raw[start:start+128]
            data = MVDataset(batch,np.zeros(len(batch),dtype=int),np.arange(len(batch)),
                             view_idx=views,normalize=self.config.normalize)
            features,logits,_ = extract(self.model,data,self.config,self.device,view_indices=views)
            if logits.shape[1]!=len(self.class_ids):
                raise ValueError('provide gesture IDs in original classifier column order')
            indices = logits.argmax(1)
            labels = self.class_ids[indices]
            host = -anomaly_scores(self.inspectors,views,features,indices,self.config,self.device)
            if enabled:
                output[start:start+len(batch)] = self.gate.predict(labels,host,batch)
            else:
                output[start:start+len(batch)] = np.where(host>=self.gate.thresholds[0],labels,-1)
        return output
