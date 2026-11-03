"""Execute ordinary Python notebook cells and persist standard Jupyter outputs.

This small runner is used because this build environment lacks Jupyter. The delivered
notebook contains no dependency on this runner; it runs normally in Jupyter/Colab.
"""
import base64
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import time
import traceback
import uuid

os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('MPLCONFIGDIR','/tmp/si252-matplotlib')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

def execute(cells, destination, prefix=''):
    scope = {'__name__':'__main__'}
    outputs = []
    stream = io.StringIO()
    figure_dir = Path(__file__).parent/'figures'
    figure_dir.mkdir(exist_ok=True)
    figure_count = 0
    def flush_stream():
        value = stream.getvalue()
        if value:
            outputs.append({'output_type':'stream','name':'stdout','text':value})
            stream.seek(0); stream.truncate(0)
    def rich_display(obj):
        flush_stream()
        data = {'text/plain': str(obj)}
        if isinstance(obj,pd.DataFrame):
            data['text/html'] = obj.to_html()
        outputs.append({'output_type':'display_data','data':data,'metadata':{}})
    def show(*args,**kwargs):
        nonlocal figure_count
        flush_stream()
        for number in plt.get_fignums():
            fig=plt.figure(number)
            buffer=io.BytesIO()
            fig.savefig(buffer,format='png',dpi=110,bbox_inches='tight')
            raw=buffer.getvalue()
            figure_count+=1
            (figure_dir/f'{prefix}{figure_count:02}.png').write_bytes(raw)
            outputs.append({'output_type':'display_data','data':{
                'image/png':base64.b64encode(raw).decode(),
                'text/plain':f'<Figure {figure_count}>'},'metadata':{}})
            plt.close(fig)
    plt.show=show
    count=0
    for index,cell in enumerate(cells):
        cell.setdefault('id',uuid.uuid4().hex[:8])
        if cell['cell_type']!='code':
            continue
        count+=1; outputs=[]; stream=io.StringIO()
        source=cell['source']
        if isinstance(source,list): source=''.join(source)
        print(f'{prefix} executing code {count}, cell {index}: {source.splitlines()[0][:90]}',flush=True)
        start=time.perf_counter()
        scope['display']=rich_display
        try:
            with contextlib.redirect_stdout(stream),contextlib.redirect_stderr(stream):
                exec(compile(source,f'{prefix}cell_{index}','exec'),scope)
                show()
            # common.py supplies a fallback in non-IPython environments; override it.
            scope['display']=rich_display
            flush_stream()
        except Exception as error:
            flush_stream()
            outputs.append({'output_type':'error','ename':type(error).__name__,
                            'evalue':str(error),'traceback':traceback.format_exc().splitlines()})
            cell['outputs']=outputs;cell['execution_count']=count
            Path(destination).write_text(json.dumps(cells,ensure_ascii=False))
            traceback.print_exc()
            raise
        cell['outputs']=outputs;cell['execution_count']=count
        cell['metadata']['execution_seconds']=round(time.perf_counter()-start,4)
        # Save after each completed cell so an interruption does not lose outputs.
        Path(destination).write_text(json.dumps(cells,ensure_ascii=False))
        print(f'  complete in {time.perf_counter()-start:.2f}s, {len(outputs)} outputs',flush=True)
        for output in outputs:
            if output.get('output_type')=='stream':
                print(output['text'][:12000],flush=True)
    return cells,scope

if __name__=='__main__':
    source=Path(sys.argv[1]);dest=Path(sys.argv[2])
    cells=json.loads(source.read_text())
    common={'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],
            'source':Path(__file__).with_name('common.py').read_text()}
    execute([common]+cells,dest,sys.argv[3] if len(sys.argv)>3 else '')
