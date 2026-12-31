from pathlib import Path
import base64, textwrap, json, zipfile, io, ast
p=Path(__file__).resolve().parents[1]
file=io.BytesIO()
with zipfile.ZipFile(file,'w',compression=zipfile.ZIP_DEFLATED) as z:
    for pat in ('custom_nodes/poker_vision/*.*','*.py','workflows/*.json','requirements.txt'):
        for src in sorted(p.glob(pat)):
            if src.is_file():
                key=src.relative_to(p).as_posix()
                content=src.read_bytes() if src.suffix in ('.npz','.png') else src.read_text('utf-8').encode()
                z.writestr(zipfile.ZipInfo(key),content,compress_type=zipfile.ZIP_DEFLATED)
encoded='\n'.join(textwrap.wrap(base64.b64encode(file.getvalue()).decode(),100))
cells=[]
def add(text,kind='code',hidden=False):
    s=text.strip()+'\n'
    meta={'cellView':'form'} if hidden else {}
    row={'cell_type':kind,'metadata':meta,'source':s.splitlines(keepends=True)}
    if kind=='code':
        ast.parse(s)
        row.update(outputs=[],execution_count=None)
    cells.append(row)
def md(s):add(s,'markdown')

md("""# Poker Vision · техасский холдем
**Домашнее задание по лекции 9.** Модель определяет улицу по изображению и запускает в ComfyUI только выбранную ветку. При сомнении расчёт останавливается.

В Google Colab выберите обычную среду Python. **Ячейки 1–3** работают без скачивания моделей и без архива. **Ячейки 4–6** устанавливают и запускают ComfyUI в текущей среде Colab. Для первой проверки оставьте режим local. Для проверки D3 Lite выберите среду GPU до запуска и включите переключатель в ячейке 4. Понадобятся интернет и около 1,7 ГБ для весов. Не публикуйте сервер наружу.

В первой ячейке встроен ZIP с исходным кодом, атласом карт и обученными параметрами. Все файлы распаковываются в новый временный каталог текущего сеанса.""")
add('''#@title 1. Подготовить проект и 9 примеров
import sys, subprocess, base64, io, zipfile, tempfile, json
from pathlib import Path
from IPython.display import display
from PIL import Image
root=Path(tempfile.mkdtemp(prefix="poker-vision-"))
project=root/'PokerVision'
payload="""'''+encoded+'''"""
with zipfile.ZipFile(io.BytesIO(base64.b64decode(payload))) as archive:
    assert all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in archive.namelist())
    archive.extractall(project)
sys.path.insert(0,str(project))
def call(*args, cwd=project):
    subprocess.run([str(x) for x in args],cwd=str(cwd),check=True)
call(sys.executable,'poker.py','--demo')
print(project)
''',hidden=True)
add('''#@title 2. Проверить математику, модель и выбор веток
call(sys.executable,'test_poker.py')
from poker import run
from custom_nodes.poker_vision.vision import table
from custom_nodes.poker_vision.report import report
for fname in ['pv_01_flop.png','pv_02_turn_quads.png','pv_03_river_win.png','pv_09_review.png']:
    with Image.open(project/'input'/fname) as im:
        result=run(im)
    d,a=result['decision'],result['analysis']
    print(fname,'→',d['route'],'|',d['reason'] if a is None else a['final'])
assert run(table('8s 7s','9s 6s Qd','Qh Qc'),1.0)['decision']['route']=='review'
''')
md("""### Своя раздача
Укажите три, четыре или пять общих карт. **s** — пики, **h** — червы, **d** — бубны, **c** — трефы. Десятка обозначается T или 10. Поставьте ? в поле opponent для равновероятных рук соперника. Для демонстрации попробуйте по очереди 9s 6s Qd, затем 9s 6s Qd Qs и 9s 6s Qd Qs 5s.""")
add('''#@title 3. Рассчитать раздачу по картинке
hero = "8s 7s" #@param {type:"string"}
board = "9s 6s Qd" #@param {type:"string"}
opponent = "Qh Qc" #@param {type:"string"}
threshold = 0.65 #@param {type:"slider",min:0,max:1,step:0.01}
picture=table(hero,board,'' if opponent.strip()=='?' else opponent)
picture.save(project/'input'/'pv_hand.png')
res=run(picture,threshold)
print(res['decision'])
display(picture.resize((640,360)))
display(report(**res).resize((1008,742) if res['analysis'] else (1008,245)))
if res['analysis']:
    a=res['analysis']
    print('Распределение лучших комбинаций к риверу')
    for hand,n in a['final_hands'].items():
        print(f"{hand:18} {n/a['boards']:.2%}")
    print('Группы карт',a['groups'])
''')
md("""### Запуск в ComfyUI
Эти ячейки выполняют реальные API-графы через локальный сервер Colab. Используется ComfyUI v0.48.0. В режиме D3 Lite дополнительно устанавливается ComfyUI-TypedDecision из ревизии лекции. При сбое подключения останутся доступными первые три ячейки. Для повторного запуска после смены режима начните с чистой среды.""")
add('''#@title 4. Установить ComfyUI и узлы в этой среде
use_d3 = False #@param {type:"boolean"}
comfy=root/'ComfyUI'
if not comfy.exists():
    call('git','clone','--branch','v0.48.0','--depth','1','https://github.com/Comfy-Org/ComfyUI.git',comfy)
call(sys.executable,'-m','pip','install','-q','-r',comfy/'requirements.txt')
call(sys.executable,'install.py',comfy)
if use_d3:
    addon=comfy/'custom_nodes'/'ComfyUI-TypedDecision'
    if not addon.exists():
        call('git','clone','https://github.com/nomadoor/ComfyUI-TypedDecision.git',addon)
    call('git','checkout','f1fefb479a59a529f9425f894f295bc25804e94a',cwd=addon)
    from huggingface_hub import hf_hub_download
    hf_hub_download(repo_id='nomadoor/d3',filename='text_encoders/d3_lite_bf16.safetensors',
                    revision='adb093808a5b14a353a36b2fa50a792743da011a',local_dir=str(comfy/'models'))
print('Готово',comfy)
''')
add('''#@title 5. Запустить сервер и проверить 4 ветки
import time, socket
from comfy_check import execute, exchange, queue
if 'pv_process' in globals() and pv_process.poll() is None:
    pv_process.terminate()
    pv_process.wait(timeout=45)
with socket.socket() as sock:
    sock.bind(('127.0.0.1',0))
    port=sock.getsockname()[1]
log=root/'comfy.log'
args=[sys.executable,'main.py','--listen','127.0.0.1','--port',str(port),'--disable-auto-launch']
if not use_d3: args.append('--cpu')
with log.open('w') as stream:
    pv_process=subprocess.Popen(args,cwd=comfy,stdout=stream,stderr=subprocess.STDOUT)
for _ in range(240):
    if pv_process.poll() is not None: break
    try:
        info=exchange(f'http://127.0.0.1:{port}/object_info/PVRoute')
        if 'PVRoute' in info: break
    except Exception: pass
    time.sleep(1)
else:
    raise RuntimeError(log.read_text(errors='replace')[-3500:])
if pv_process.poll() is not None: raise RuntimeError(log.read_text(errors='replace')[-3500:])
try:
    outputs=list(execute(comfy,port,'local'))
    print('Базовый граф прошёл четыре проверки.')
    for path, row in outputs:
        print(row['decision']['route'], path.name)
        pic=Image.open(path)
        pic.thumbnail((850,640))
        display(pic)
    if use_d3:
        d3_outputs=list(execute(comfy,port,'d3'))
        print('D3 Lite, совпадений маршрута с эталоном',
              sum(x[1]['decision']['route']==y[1]['decision']['route'] for x,y in zip(outputs,d3_outputs)), 'из 4')
except Exception:
    print(log.read_text(errors='replace')[-3500:])
    raise
''')
add('''#@title 6. Пропустить свою раздачу из ячейки 3 через граф и показать результат
import shutil
shutil.copyfile(project/'input/pv_hand.png',comfy/'input/pv_hand.png')
graph=json.loads((project/'workflows/02_Load_image.api.json').read_text('utf-8'))
graph['1']['inputs']['image']='pv_hand.png'
graph['2']['inputs'].update(model='d3' if use_d3 else 'local',threshold=threshold)
item=queue(graph,port)
png=comfy/'output'/item['subfolder']/item['filename']
print(png,png.with_suffix('.json'))
display(Image.open(png))
report_data=json.loads(png.with_suffix('.json').read_text('utf-8'))
print(report_data['decision'])
if not use_d3:
    assert report_data['decision']['route']==res['decision']['route']
    if report_data['analysis'] is not None:
        assert report_data['analysis']['final']==res['analysis']['final']
    print('Маршрут и результат ComfyUI совпали с проверкой в Python.')
''')
md("""### Сохранение результатов
Запустите ячейку 7 до завершения сеанса. Она проверяет таблицу и пары PNG/JSON, затем создаёт архив. Для автоматического скачивания отметьте download. Можно забрать файл вручную с панели «Файлы» по напечатанному пути. Редактор открывается отдельно в ячейке 8.""")
add('''#@title 7. Проверить и скачать результаты
download = False #@param {type:"boolean"}
import csv, shutil
from comfy_check import CASES, verify
run_dir=comfy/'output'/'PokerVision'
csv_file=run_dir/'checks_local.csv'
if not csv_file.is_file():
    raise FileNotFoundError('Нет checks_local.csv. Проверьте, завершилась ли ячейка 5.')
with csv_file.open(encoding='utf-8-sig',newline='') as stream:
    rows=list(csv.DictReader(stream))
expected={case[1]:case for case in CASES}
if len(rows)!=len(expected) or {r['expected'] for r in rows}!=set(expected):
    raise ValueError('Нужно четыре разных контрольных маршрута. Повторите ячейку 5.')
for row in rows:
    img=run_dir/row['file']
    with Image.open(img) as saved:
        saved.verify()
    data=json.loads(img.with_suffix('.json').read_text('utf-8'))
    case=expected[row['expected']]
    if verify(data,case,'local')!=row['status'] or row['route']!=case[1]:
        raise ValueError('Несовпадение результата с таблицей для '+img.name)
    print(row['status'],row['route'],img.name)
archive_path=shutil.make_archive(str(root/'PokerResults'),'zip',run_dir)
print('Архив готов:',archive_path)
if download:
    from google.colab import files
    files.download(archive_path)
''')
md("""### Редактор ComfyUI в блокноте
Ячейка 8 нужна только для просмотра графа. В редакторе откройте Workflows → PokerVision → 02_Load_image и нажмите Run. При ограничениях браузера или прокси окно может остаться пустым. Архив из ячейки 7 и выполненные расчёты от него не зависят. Если процесс остановился, повторите ячейки 5–6, затем 8.""")
add('''#@title 8. Открыть редактор внутри Colab
from urllib.request import urlopen
def show_editor(port):
    try:
        with urlopen(f'http://127.0.0.1:{port}/',timeout=6) as reply:
            if reply.headers.get_content_type()!='text/html':
                print('Сервер отвечает, но не вернул HTML редактора. Проверьте журнал ячейки 5.')
                return
    except OSError as exc:
        print('Редактор по локальному адресу недоступен.',exc)
        print('Если сеанс активен, проверьте вывод ячейки 5. Архив можно сохранить отдельно в ячейке 7.')
        return
    from google.colab import output
    print('Сервер вернул страницу редактора. Если видна ошибка прокси, используйте отчёты из ячейки 7.')
    output.serve_kernel_port_as_iframe(port, height=820)
if 'port' in globals():
    show_editor(port)
else:
    print('В этом сеансе ещё не запущен сервер. Выполните ячейки 1–6.')
''')
notebook={'nbformat':4,'nbformat_minor':4,'metadata':{'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'},'colab':{'name':'PokerVision_Colab.ipynb'}},'cells':cells}
s=json.dumps(notebook,ensure_ascii=False,indent=1)
(p/'PokerVision_Colab.ipynb').write_text(s,encoding='utf-8',newline='\n')
print('Notebook ready',len(s))
