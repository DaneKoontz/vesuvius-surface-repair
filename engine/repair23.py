"""Local surface review. The new depth correction is opt-in and can never export a chart."""
from pathlib import Path
import sys,csv,json,argparse,hashlib,tempfile
ROOT=Path(__file__).resolve().parents[1]

from repair_gaps import read_chart,save_chart,read_array,digest,whole,contacts,irr,tr,LocalField,np
import contact23
import edge21 as adaptive,basis21,sheet22,trace22,depth23,profile22
import track20 as tt,sections20 as sections,support20 as support
WEIGHTS=ROOT/'coefficients/review.json'
HASH='34fada4b672390de346b0f2db05dac1adf3349e0024a365c9e61fc7054c4b0ce'
HEADER='964a946e6a1a62b73ef92898b7f71d31719280ef0f94fc4967b1080a6d64dc6c'
M7HEADER='273a0f6e79f3270ba18e57efb041c9ad39cad049cd50cdcb89374f697e3e4ac7'
POLICY=ROOT/'coefficients/policy.json'
LIMIT_HASH='5b67852403a6987a33b9eb7fd42cd7a9b0cca5c871203806058ff6e38514f429'
ACQUISITIONS={
   '1203':('20250820131727',HEADER,M7HEADER,[18977,6844,6844],12651),
   '1447':('20250521151220','55afda2ebb68ddb376a33f87d8d624683162e9cef3bc7d36fc5fb92eb1b9fb60',
           '534fb144c6c304ee534d044196a200e25987660896b0642e41e8c0cd80fb7d82',[24297,8343,8343],16198)}
ACQUISITIONS.update({
   '0139':('20250728140407','562679cffc09a94b7342a38c37e49f433a4dfa6e3c93b7599dbeaec791186a35','bfa5674dd57fdfc8f1c1a19b48374797227ac7d27c899a0d4bdb7105c8cbe730',[20974,6621,6621],13982),
   '0814':('20250804134230','acad9dbc41bf7c9b5b983cdfd802308691e427ebb1a1a675561df717d50332a0','8c94082ffdaf41d4a22a2f791cd8b87b8ee9188052e041388e0911ce044bea9d',[19390,5784,5784],12926)})
def guarded23(g,m,p,ct,m7,priority,limit):
    if priority>limit:return p,dict(applied=False,reason='review threshold')
    if not 92<=int(m.sum())<=146:return p,dict(applied=False,reason='outside tested sizes')
    profiles,v=profile22.scanlines(p,m,(ct,m7))
    z,stats=depth23.refine(g,m,p,profiles,v)
    return z['depth'],dict(applied=not bool(stats['guard23']),reason=stats['guard23'],**stats)
def validate(chart,level,detector,dst,scroll='1203'):
    if scroll not in ACQUISITIONS:raise ValueError('Unsupported acquisition')
    _,header,m7header,_,_=ACQUISITIONS[scroll]
    if dst.exists() or dst.is_symlink():raise FileExistsError(dst)
    if any(dst.resolve().is_relative_to(p.resolve()) for p in (chart,level,detector) if p is not None):raise ValueError('Use an independent output directory')
    if digest(WEIGHTS)!=HASH or digest(POLICY)!=LIMIT_HASH:raise ValueError('Review model mismatch')
    for path,h in [(level,header),(detector,m7header)]:
        if path is not None and digest(path/'.zarray')!=h:raise ValueError('Expected the documented native level-0 headers')
