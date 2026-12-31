"""Build matching visual (0.4) and API workflows from one wiring specification."""
import json
from pathlib import Path
from custom_nodes.poker_vision import NODE_DISPLAY_NAME_MAPPINGS

ROOT=Path(__file__).parent/'workflows'


def build(source,model):
    graph={}
    api={}
    links=[]
    def add(i,t,pos,size,ports,values=None,title=None):
        values=values or {}
        title=title or NODE_DISPLAY_NAME_MAPPINGS.get(t,t)
        n={'id':i,'type':t,'pos':pos,'size':size,'flags':{},'order':i-1,'mode':0,
           'inputs':[],'outputs':[{'name':name,'type':typ,'links':[],'slot_index':j}
                                 for j,(name,typ) in enumerate(ports)],
           'title':title,'properties':{'Node name for S&R':t},'widgets_values':list(values.values())}
        graph[i]=n
        api[str(i)]={'class_type':t,'inputs':values.copy(),'_meta':{'title':title}}
        return n
    def connect(a,b,key):
        port=graph[a]['outputs'][0]
        dest=graph[b]['inputs']
        idx=len(links)+1
        links.append([idx,a,0,b,len(dest),port['type']])
        dest.append({'name':key,'type':port['type'],'link':idx})
        port['links'].append(idx)
        api[str(b)]['inputs'][key]=[str(a),0]
    if source=='image':
        n=add(1,'LoadImage',[0,200],[340,400],[('IMAGE','IMAGE'),('MASK','MASK')],
              {'image':'pv_01_flop.png'},'01  /  Load a table')
        n['widgets_values'].append('image')
    else:
        add(1,'PVTable',[0,200],[335,150],[('IMAGE','IMAGE')],
            {'hero':'8s 7s','board':'9s 6s Qd','opponent':'Qh Qc'},'01  /  Enter cards')
    add(2,'PVDecision',[420,200],[275,130],[('decision','PV_DECISION')],
        {'model':model,'threshold':.65},'02  /  Classify the street')
    connect(1,2,'image')
    for i,k in enumerate(['flop','turn','river','review'],3):
        n=add(i,'PV'+k.title(),[800,(i-3)*160],[250,80],[('analysis','PV_RESULT')])
        n.update(color='#43342c' if i==6 else '#223b39',bgcolor='#272f32')
        connect(2,i,'decision')
    add(7,'PVRoute',[1160,210],[245,170],[('selected','PV_RESULT')],title='03  /  Evaluate one branch')
    connect(2,7,'decision')
    for i,k in enumerate(['flop','turn','river','review'],3):
        connect(i,7,k)
    add(8,'PVArchive',[1500,100],[555,510],[],title='04  /  Save report + data')
    connect(7,8,'result')
    if source=='cards':
        add(9,'PreviewImage',[0,435],[345,270],[('images','IMAGE')],title='Table preview')
        connect(1,9,'images')
    visual={'last_node_id':max(graph),'last_link_id':len(links),'nodes':list(graph.values()),
            'links':links,'groups':[],'config':{},'extra':{'ds':{'scale':.61,'offset':[66,100]}},'version':.4}
    return visual,api


if __name__=='__main__':
    ROOT.mkdir(exist_ok=True)
    for name,src,model in [('01_Enter_cards','cards','local'),('02_Load_image','image','local'),
                           ('03_D3_Lite','image','d3')]:
        for suffix,graph in zip(['','.api'],build(src,model)):
            (ROOT/(name+suffix+'.json')).write_text(json.dumps(graph,ensure_ascii=False,indent=2),encoding='utf-8')
