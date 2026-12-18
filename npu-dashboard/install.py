import os,sys,shutil,plistlib,subprocess
from pathlib import Path
root=Path(__file__).resolve().parent
dest=Path.home()/'Library/Application Support/QimingNPU'
label='local.qiming.npu-board'
domain=f'gui/{os.getuid()}'
plist=Path.home()/f'Library/LaunchAgents/{label}.plist'
dest.mkdir(mode=0o700,parents=True,exist_ok=True)
plist.parent.mkdir(parents=True,exist_ok=True)
for file in ['server.py','inventory.json','dashboard.html']:
    shutil.copyfile(root/file,dest/file)
cfg=dict(Label=label,WorkingDirectory=str(dest),ProgramArguments=[sys.executable,str(dest/'server.py')],RunAtLoad=True,KeepAlive=True,ThrottleInterval=30,StandardErrorPath=str(dest/'error.log'))
if plist.exists():
    assert plistlib.loads(plist.read_bytes())['WorkingDirectory']==str(dest)
    subprocess.run(['launchctl','bootout',domain+'/'+label],capture_output=True)
plist.write_bytes(plistlib.dumps(cfg))
subprocess.run(['launchctl','bootstrap',domain,str(plist)],check=True)
