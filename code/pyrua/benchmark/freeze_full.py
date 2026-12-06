
from pathlib import Path
import argparse,hashlib,json,subprocess

SOURCE=Path(__file__).resolve().parents[1]
EXCLUDED={'.git','private','runs','results','__pycache__','.pytest_cache','services','cases','gifs','gpu_owners'}


def relocate_data(code):
    replacements={str(SOURCE):str(code)}
    config=code/'config/libero/config.yaml'
    config.write_text(config.read_text().replace(str(SOURCE),str(code)))
    records=[]
    for path in (code/'config/calibration').glob('*.json'):
        data=json.loads(path.read_text())
        if data.get('backend')!='pyrua-rpent' or 'nominal_xml' not in data:continue
        before=data['nominal_xml'];after=before.replace(str(SOURCE),str(code))
        if before==after:continue
        old_digest=data['nominal_sha256']
        assert hashlib.sha256(before.encode()).hexdigest()==old_digest
        data.update(nominal_xml=after,nominal_sha256=hashlib.sha256(after.encode()).hexdigest(),
            snapshot_path_relocation=dict(source_profile=str(SOURCE/path.relative_to(code)),
                source_nominal_sha256=old_digest,physics_changed=False))
        path.write_text(json.dumps(data,indent=2)+'\n')
        check=dict(data);check.pop('snapshot_path_relocation')
        original=json.loads((SOURCE/path.relative_to(code)).read_text())
        check['nominal_xml']=before;check['nominal_sha256']=old_digest
        assert check==original
        records.append(dict(file=str(path.relative_to(code)),source_nominal_sha256=old_digest,
            frozen_nominal_sha256=data['nominal_sha256'],changes='absolute asset paths only; calibration values identical'))
    return records


def main(out):
    out=out.resolve();out.mkdir(parents=True,exist_ok=True);code=out/'code'
    if code.exists():raise ValueError('fresh snapshot directory required')
    subprocess.run(['git','clone','--shared','--no-checkout','--quiet',str(SOURCE),str(code)],check=True)
    for p in SOURCE.iterdir():
        if p.name in EXCLUDED:continue
        subprocess.run(['cp','-a','--reflink=auto',str(p),str(code/p.name)],check=True)
    relocations=relocate_data(code)
    diff=subprocess.check_output(['git','diff','--binary'],cwd=SOURCE)
    (out/'working_tree_before.patch').write_bytes(diff)
    files={}
    for p in code.rglob('*'):
        if p.is_file() and '.git' not in p.relative_to(code).parts and '__pycache__' not in p.parts:
            if p.suffix in ('.py','.json','.yaml','.yml','.md','.sh'):
                files[str(p.relative_to(code))]=hashlib.sha256(p.read_bytes()).hexdigest()
    (out/'snapshot_manifest.json').write_text(json.dumps(dict(source=str(SOURCE),code=str(code),
        git_head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=SOURCE,text=True).strip(),
        current_worktree=True,credentials_copied=False,relocations=relocations,files=files),indent=2)+'\n')
    assert not (code/'private').exists()
    print('SNAPSHOT',code,flush=True)
    print('SOURCE_FILES',len(files),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description='Freeze the effective working tree, excluding secrets and experiment outputs.');p.add_argument('--out',required=True,type=Path)
    main(p.parse_args().out)
