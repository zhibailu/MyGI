"""Run endpoint-only quality cases through the running console's regional API.

Example: python tools/navigation/check_routes.py tests/fixtures/navigation/route-queries.json OUTPUT.json
Each query receives an ordinary production record; this tool never controls the game.
"""
import argparse
import json
from pathlib import Path
from urllib.request import Request, urlopen


def run(cases, output, base):
    token=json.load(urlopen(base+'/api/session',timeout=10))['token']
    results=[]
    for case in cases:
        payload=dict(goal=case['goal'],portal_id=case['portal_id'])
        request=Request(base+f'/api/world/{case.get("region","mondstadt")}/routes',
            data=json.dumps(payload).encode('utf-8'),
            headers={'content-type':'application/json','x-mygi-token':token})
        result=json.load(urlopen(request,timeout=180))
        results.append(dict(case=case,result=result))
        output.parent.mkdir(parents=True,exist_ok=True)
        output.write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
        route=result['route']
        print(case['name'],route['status'],route['length'],route['query_ms'],result['id'],flush=True)
    return results


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cases',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--url',default='http://127.0.0.1:8767')
    args=parser.parse_args()
    run(json.loads(args.cases.read_text(encoding='utf-8')),args.output,args.url.rstrip('/'))
