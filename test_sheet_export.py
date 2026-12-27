# Python 3.12 | test_sheet_export.py | verify a completed Forge3D job, offline
import json
from pathlib import Path
import sys
import numpy as np
from sheet_rig import Binary, MOTIONS


def verify(folder):
    report=json.loads((folder/'report.json').read_text(encoding='utf8'))
    assert report['visual_approval'] is False
    expected={p.stem for p in MOTIONS.glob('*.glb')}|{'Respirar'}
    assert len(expected)==36
    for variant in ('model','combat','sling'):
        result=report['variants'][variant]
        assert all(not item['review'] for item in result['silhouettes'].values())
        assert len(result['silhouettes'])==4
        glb=Binary((folder/(variant+'.glb')).read_bytes())
        doc=glb.doc
        assert len(doc['skins'][0]['joints'])==22
        assert {a['name'] for a in doc['animations']}==expected
        for node in doc['nodes']:
            if 'mesh' not in node:
                continue
            assert node['skin']==0
            for prim in doc['meshes'][node['mesh']]['primitives']:
                attrs=prim['attributes']
                w=glb.read(attrs['WEIGHTS_0'])
                indices=glb.read(attrs['JOINTS_0'])
                assert np.all(w>=0) and np.allclose(w.sum(1),1) and indices.max()<22
                if node['name'] in ('Blade','Hilt','Bindings'):
                    names={doc['nodes'][doc['skins'][0]['joints'][i]]['name'] for i in np.unique(indices[w>0])}
                    assert names=={'mixamorigSpine2' if variant=='sling' else 'mixamorigRightHand'}
        samples=0
        for item in doc['animations']:
            moving=False
            for s in item['samplers']:
                t=glb.read(s['input']).ravel()
                v=glb.read(s['output'])
                assert len(t)==len(v)>1 and (np.diff(t)>0).all()
                assert np.isfinite(v).all()
                if v.shape[1]==4:
                    assert np.allclose(np.linalg.norm(v,axis=1),1,atol=1e-5)
                    assert (np.sum(v[1:]*v[:-1],axis=1)>=-1e-5).all()
                moving |= np.ptp(v,axis=0).max()>1.e-4
                samples+=len(v)
            assert moving,item['name']
        print(variant, 'OK',len(expected),'actions,',samples,'channel samples')


if __name__=='__main__':
    verify(Path(sys.argv[1]))

