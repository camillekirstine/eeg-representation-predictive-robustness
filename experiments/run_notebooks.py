"""Execute one numbered project notebook at a time with fresh kernels in a separate checkout."""
import os,sys,time,nbformat
from pathlib import Path
from nbclient import NotebookClient
root=Path(__file__).resolve().parents[1]
os.chdir(root/'notebooks')
os.environ['PYTHONPATH']=os.pathsep.join(map(str,[root/'src',root]))
os.environ['PATH']=str(Path(sys.executable).parent)+os.pathsep+os.environ['PATH']
os.environ['MPLCONFIGDIR']=str(root/'.mpl-cache')
os.environ['JUPYTER_RUNTIME_DIR']=str(root/'.kernel-runtime')
os.environ['IPYTHONDIR']=str(root/'.ipython')
os.environ['OMP_NUM_THREADS']='4'
os.environ['VECLIB_MAXIMUM_THREADS']='2'
def run(n):
    path=next(Path('.').glob(f'{int(n):02d}_*.ipynb'))
    doc=nbformat.read(path,4)
    for c in doc.cells:
        if c.cell_type=='code': c.outputs=[]; c.execution_count=None
    def progress(cell,cell_index,**kwargs):
        print(time.strftime('%H:%M:%S'),path.name[:2],cell_index,flush=True)
    client=NotebookClient(doc,kernel_name='python3',timeout=7200,on_cell_start=progress)
    try: client.execute()
    finally: nbformat.write(doc,path)
    print('PASS',path.name,flush=True)
if __name__=='__main__':
    for n in sys.argv[1:]:run(n)
