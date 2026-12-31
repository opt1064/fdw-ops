"""Read-only monitor. Source is the completed PNG list and observed event log."""
from panel import *
import gi,zlib
gi.require_version('Gtk','3.0')
from gi.repository import Gtk,Gdk,GLib,GdkPixbuf
raw=Path(sys.argv[1]).resolve()
b=Board(raw)
w=Gtk.Window(title="FDW-OPS   |   Isaac Sim   ·   판재 12장 재용접 회송·공급 버퍼 최적화   ·   운전 모니터")
w.set_default_size(1600,900)
w.connect('destroy',lambda *_:Gtk.main_quit())
view=Gtk.Image()
w.add(view)
prev=-1
feed=next(raw.glob('*.world.gz')).open('rb')
stream=zlib.decompressobj(31)
tail=b''
step=0
pose={}
movie=False
def refresh():
    global prev,tail,step,movie
    if (raw.parent/'show-film').is_file():
        Gtk.main_quit()
        return False
    frames=list(csv.DictReader((raw/'frames.csv').open()))
    if not frames:return True
    wanted={int(q['tick']) for q in frames[-7:]}
    while data:=feed.read(256*1024):
        block=(tail+stream.decompress(data)).split(b'\n')
        tail=block.pop()
        for s in block:
            step+=1
            if step in wanted or step==1:
                pose[step]=json.loads(s)['carriers']
    row=next((q for q in reversed(frames[-6:]) if int(q['tick']) in pose),frames[-1])
    i=int(row['index'])
    finished=(raw/'status').exists()
    if i<=prev and not finished:return True
    b.gather()
    t=int(row['tick'])
    pos=pose.get(max(1,t))
    mode='운전 중  ·  최근 촬영'
    if finished:
        mode='운전 종료' if (raw/'status').read_text().strip()=='0' else '중단  ·  확인 필요'
    with Image.open(raw/'frames'/f'{i:05d}.png') as image:
        s=b.render(t,image,pos,mode)
    x,y=w.get_size()
    m=min(x/1920,y/1080)
    pix=GdkPixbuf.Pixbuf.new_from_bytes(GLib.Bytes.new(s.tobytes()),GdkPixbuf.Colorspace.RGB,False,8,1920,1080,1920*3)
    view.set_from_pixbuf(pix.scale_simple(round(m*1920),round(m*1080),GdkPixbuf.InterpType.BILINEAR))
    if not i%20 or prev==-1 or finished:print('capture',i,t,mode,flush=True)
    prev=i
    if finished:
        GLib.timeout_add_seconds(6,check_end)
    return not finished
def check_end():
    if (raw.parent/'show-film').is_file():
        Gtk.main_quit()
        return False
    return True
def key(win,event):
    global prev
    k=Gdk.keyval_name(event.keyval)
    if k=='Escape':w.unfullscreen()
    if k=='F11':w.fullscreen()
    if k in ('q','Q'):w.close()
    prev=-1
w.connect('key-press-event',key)
w.show_all()
GLib.timeout_add(750, lambda: w.fullscreen() or False)
GLib.timeout_add(1100,refresh)
Gtk.main()
