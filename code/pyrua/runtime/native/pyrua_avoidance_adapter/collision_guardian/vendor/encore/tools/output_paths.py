
from __future__ import annotations
from datetime import datetime
import json
from pathlib import Path
import re
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[1]
TIMEZONE=ZoneInfo('Asia/Shanghai')


def _slug(value):
    text=re.sub(r'[^a-zA-Z0-9_-]+','-',str(value)).strip('-_')
    if not text:raise ValueError('nonempty experiment/scope required')
    return text


def new_run_dir(experiment,scope,seed,*,root=None,now=None):
    moment=now or datetime.now(TIMEZONE)
    if moment.tzinfo is None:raise ValueError('an explicit timestamp must be timezone-aware')
    moment=moment.astimezone(TIMEZONE)
    directory=Path(root) if root is not None else ROOT/'outputs'
    return directory/moment.strftime('%Y-%m-%d')/(
        moment.strftime('%Y%m%d_%H%M%S')+f'__{_slug(experiment)}__{_slug(scope)}__seed{_slug(seed)}')


def resolve_archived_path(path,*,root=None):
    
    candidate=Path(path)
    if candidate.exists():return candidate
    project=Path(root) if root is not None else ROOT
    index=project/'outputs/archive_index.json'
    if not index.is_file():return candidate
    data=json.loads(index.read_text())
    absolute=candidate if candidate.is_absolute() else project/candidate
    text=str(absolute)
    exact=data.get('file_replacements',{}).get(text)
    if exact:return project/exact
    for source,target in sorted(data.get('paths',{}).items(),key=lambda p:len(p[0]),reverse=True):
        old=str(project/source)
        if text==old or text.startswith(old+'/'):
            moved=project/target/text[len(old):].lstrip('/')
            replacement=data.get('file_replacements',{}).get(str(moved))
            return project/replacement if replacement else moved
    return candidate
