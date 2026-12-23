"""Publish fixed aggregate counts only at completed serial queue boundaries."""
import argparse
from collections import Counter
import json
import time
from campaign_extension import BASE, ROOT, plan
from campaign_milestones import publish


def snapshot(jobs, events):
    statuses=Counter()
    accounted=0
    for job in jobs:
        event=events.get(job)
        if event is None:
            return None
        if event['returncode'] or event['failed']:
            accounted+=1
    for path in (BASE/'runs').glob('*/result.json'):
        mtime=path.stat().st_mtime
        if any(events[key]['start']<=mtime<=events[key]['end'] for key in jobs):
            status=json.loads(path.read_text(encoding='utf-8-sig')).get('status')
            statuses[status if status in {'completed','failed','blocked'} else 'other']+=1
    lines=['# SeamGuard research queue | execution summary','',
           'This checkpoint counts new local trial records during the listed jobs. Previously finished trials may have been skipped. A completed trial does not approve a model for production.','',
           f'- Jobs reaching an exit code — {len(jobs)}',
           f'- Jobs with execution errors — {accounted}',
           f'- Completed trial records — {statuses["completed"]}',
           f'- Failed trial records — {statuses["failed"]}',
           f'- Missing prerequisites — {statuses["blocked"]}',
           '', '| Job | Exit code |', '|---|---:|']
    for name in jobs:
        lines.append(f'| {name} | {int(events[name]["returncode"])} |')
    return '\n'.join(lines)+'\n'


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--watch-publish',type=int,metavar='PENDING_PID')
    args=parser.parse_args()
    names=[j[0] for j in plan()]
    groups={'pending_tabular':names[:8], 'pending_decisions_and_manuals':names[8:11],
            'pending_vision':names[11:]}
    started=time.time()
    if not args.watch_publish:
        print(groups)
        return
    active=False
    while groups:
        state=json.loads((BASE/'campaign_state.json').read_text())
        if state['pid']!=args.watch_publish:
            if active or time.time()-started>7*86400:
                return
        else:
            active=True
            events={}
            for line in (BASE/'queue_events.jsonl').read_text().splitlines():
                try:
                    event=json.loads(line)
                except ValueError:
                    continue
                if event['start']>=started:
                    events[event['job']]=event
            for group,jobs in list(groups.items()):
                body=snapshot(jobs,events)
                if body:
                    publish(group,body)
                    del groups[group]
            if state['status'] in ('Interrupted','Paused','Queue ended') or time.time()-state['updated']>86400:
                return
        time.sleep(60)


if __name__=='__main__':
    main()
